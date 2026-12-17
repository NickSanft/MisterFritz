/**
 * What he does, and when (plans/18-fritz-model.md, M4): the director of his
 * clips. Every frame the page says how things stand, and `tick` says which
 * act to begin, or that the one that is on is over.
 *
 * - One act at a time. Listening comes before a bow.
 * - He bows as he first appears, and as his prompt opens; never while he has
 *   a turn to see to, nor over a bow that is still on. A bow that can't be
 *   made when it is due isn't made later.
 * - He listens, leaning in with a hand to where an ear would be, for as long
 *   as push-to-talk is held.
 * - With no motion he does neither, and stops what he is doing.
 * - An act that reaches further to a side than his window does isn't played:
 *   Arrange can make it narrow.
 *
 * Kept pure: main.ts plays what it says.
 */
import type { Play } from "./clips";

/** The shell's word that the owner has opened his prompt. */
export const GREET_EVENT = "avatar:greet";

export type ActName = "bow" | "listen";

export interface Act extends Required<Omit<Play, "clip">> {
  /** How far to either side of his middle he gets in it, as a share of his
   * height (acts.test.ts measures it). */
  reach: number;
}

export const ACTS: Readonly<Record<ActName, Act>> = Object.freeze({
  bow: Object.freeze({ loop: false, head: true, fade: 0.25, reach: 0.235 }),
  // Held still, so its easing is his whole way there and back.
  listen: Object.freeze({ loop: true, head: true, fade: 0.5, reach: 0.25 }),
});
export const ACT_NAMES = Object.keys(ACTS) as ActName[];

/** Room left between his furthest reach and his window's side, for his
 * coat's swing and his own, as a share of his height. */
export const SPARE = 0.02;
/** Seconds from his first frame to his bow, for an eye to find him. */
export const FIRST_BOW_S = 0.6;

/** How things stand this frame. */
export interface Standing {
  /** Push-to-talk is held. */
  listening: boolean;
  /** He has a turn to see to, or something left to say. */
  busy: boolean;
  /** The theme's motion, 0 to 1. */
  motion: number;
  /** How far his window goes to either side of his middle, as a share of his
   * height (framing.ts, `roomBeside`). */
  room: number;
  /** A clip is on him, or going. */
  playing: boolean;
}

export class Director {
  private on: ActName | null = null;
  /** Seconds until a bow that is due. */
  private due: number | null = null;

  /** He is to bow, `after` seconds from now. */
  greet(after = 0): void {
    this.due = after;
  }

  /** The act to begin now, null to leave off, or undefined: go on as he is. */
  tick(dt: number, now: Standing): ActName | null | undefined {
    // A bow ends by itself.
    if (!now.playing) this.on = null;
    const may = (act: ActName) => now.motion > 0 && ACTS[act].reach + SPARE <= now.room;
    const bows = this.due !== null && (this.due -= dt) <= 0;
    if (bows) this.due = null;
    if (now.listening && may("listen")) return this.on === "listen" ? undefined : (this.on = "listen");
    if (this.on !== null && (this.on === "listen" || !may(this.on))) return (this.on = null);
    if (bows && this.on === null && !now.busy && may("bow")) return (this.on = "bow");
    return undefined;
  }
}
