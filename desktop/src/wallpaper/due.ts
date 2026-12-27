/**
 * The study scene's due list (plan 28, F1). Each part of the scene that
 * changes by itself is a layer, which says when it is next to be drawn, and
 * the scene's timer sleeps until the soonest: what the scene costs is the
 * sum of what its layers ask for, and nothing in between.
 *
 * What costs is how much of the screen a frame changes, and Chromium takes a
 * frame's changes as one box round all of them: a flame at the left and an
 * ember at the right, in one frame, are the whole screen between them. So a
 * tick draws one layer, and with it only those it takes no more to draw at
 * once than one after the other; the rest come in the ticks right after.
 *
 * Pure but for the timer, a setTimeout as the avatar's (PacedLoop.ts), and
 * never requestAnimationFrame.
 */
import { browserClock, type Clock } from "../shared/clock";
import type { Loop } from "./scene";

/** A part of the page, in CSS pixels. */
export interface Box {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

export interface Layer {
  /** When it is next to be drawn, by the page's clock (ms): what is past is
   * now, and Infinity, not while things stay as they are. */
  due(): number;
  /** How much sooner than that it may as well be drawn, with another (ms). */
  readonly early?: number;
  /** What drawing it changes of the page now. */
  box(): Box;
  /** What it drew stays true until it is due, whatever else changes. */
  readonly keeps?: boolean;
  draw(): void;
}

/** The least time between two ticks (ms): two within one of the screen's own
 * frames would be one to Chromium, in one box. */
export const GAP_MS = 20;

const area = (b: Box): number => Math.max(0, b.right - b.left) * Math.max(0, b.bottom - b.top);

/** The box round two. */
export function round(a: Box, b: Box): Box {
  return {
    left: Math.min(a.left, b.left),
    top: Math.min(a.top, b.top),
    right: Math.max(a.right, b.right),
    bottom: Math.max(a.bottom, b.bottom),
  };
}

/** When a layer drawn at `now` counts as drawn, `each` ms after `last`: when
 * it was due, if it was only late, so that one drawn thirty times a second is,
 * though every timer comes a little after its time. Early, or late by a whole
 * step or more: now. Pure. */
export function steady(last: number, each: number, now: number): number {
  const due = last + each;
  return now >= due && now - due < each ? due : now;
}

export class DueList {
  private last = Number.NEGATIVE_INFINITY;

  constructor(private readonly layers: readonly Layer[]) {}

  /** One of the timer's ticks: draw the layer that has waited longest, and
   * those due that it costs no more to draw with it. How many were. */
  tick(now: number): number {
    const due = this.layers.filter((l) => l.due() - (l.early ?? 0) <= now).sort((a, b) => a.due() - b.due());
    const first = due.find((l) => l.due() <= now);
    if (!first) return 0;
    this.last = now;
    let box = first.box();
    const together = [first];
    for (const l of due) {
      if (l === first) continue;
      const other = l.box();
      const both = round(box, other);
      if (area(both) > area(box) + area(other)) continue;
      box = both;
      together.push(l);
    }
    for (const l of this.layers) if (together.includes(l)) l.draw();
    return together.length;
  }

  /** Something about the scene changed (a new size, its colours, a still
   * frame): draw all of it now, but a layer that keeps, unless it is due. */
  all(now: number): void {
    this.last = now;
    for (const l of this.layers) if (!l.keeps || l.due() - (l.early ?? 0) <= now) l.draw();
  }

  /** How long the timer may sleep from `now` (ms). */
  wait(now: number): number {
    const soonest = Math.min(...this.layers.map((l) => l.due()));
    return Math.max(0, soonest - now, this.last + GAP_MS - now);
  }
}

/** The longest a timer is set for (setTimeout takes no more than a signed
 * 32-bit count of milliseconds). */
const LONGEST_MS = 2 ** 31 - 1;

/** The scene's timer: ticks as it starts, then whenever `wait` says, asked
 * after each tick. */
export class DueLoop implements Loop {
  private timer: unknown = null;
  private on = false;
  private last: number | null = null;

  constructor(
    private readonly tick: (dt: number) => void,
    private readonly wait: () => number,
    private readonly clock: Clock = browserClock,
  ) {}

  get running(): boolean {
    return this.on;
  }

  /** A running one is left as it is, but one with nothing it waits for
   * (`wait` had no end) starts afresh: things may have changed since. */
  start(): void {
    if (this.on && this.timer !== null) return;
    this.on = true;
    this.last = null;
    this.arm(0);
  }

  /** Stop at once: no further tick runs, even one already set. */
  stop(): void {
    this.on = false;
    this.disarm();
  }

  /** Something may be due sooner than it was: look again. */
  wake(): void {
    if (this.on) this.arm(this.wait());
  }

  private disarm(): void {
    if (this.timer !== null) this.clock.clearTimeout(this.timer);
    this.timer = null;
  }

  private arm(ms: number): void {
    this.disarm();
    if (ms < Number.POSITIVE_INFINITY) this.timer = this.clock.setTimeout(() => this.step(), Math.min(LONGEST_MS, Math.max(0, ms)));
  }

  private step(): void {
    this.timer = null;
    const now = this.clock.now();
    // Its first is a frame out of turn: nothing has been on its way.
    const dt = this.last === null ? 0 : Math.max(0, now - this.last) / 1000;
    this.last = now;
    try {
      this.tick(dt);
    } catch (e) {
      // One bad frame never stops the scene.
      console.error("the scene's frame failed", e);
    }
    if (this.on) this.arm(this.wait());
  }
}
