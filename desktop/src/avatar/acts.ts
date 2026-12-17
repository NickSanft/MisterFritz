/**
 * What he does, and when (plans/18-fritz-model.md, M4 and M5): the director of his
 * clips. Every frame the page says how things stand, and `tick` says which
 * act to begin, or that the one that is on is over.
 *
 * - One act at a time. Listening comes before his work, and his work before
 *   a bow.
 * - He bows as he first appears, and as his prompt opens; never while he has
 *   a turn to see to, nor over a bow that is still on. A bow that can't be
 *   made when it is due isn't made later.
 * - He listens, leaning in with a hand to where an ear would be, for as long
 *   as push-to-talk is held.
 * - While a tool runs he does what the brain says it is (`Progress.act`): he
 *   reads a tome, or writes in the air. He leaves off when his words come, or
 *   the turn is over, but not before he has had time to be seen at it, unless
 *   to listen or for other work.
 * - With no motion he does none of it, and stops what he is doing.
 * - An act that reaches further to a side than his window does isn't played:
 *   Arrange can make it narrow.
 *
 * Kept pure: main.ts plays what it says.
 */
import type { Play } from "./clips";

/** The shell's word that the owner has opened his prompt. */
export const GREET_EVENT = "avatar:greet";

export type ActName = "bow" | "listen" | "read" | "write";

export interface Act extends Required<Omit<Play, "clip">> {
  /** How far to either side of his middle he gets in it, or on his way out
   * of it at any moment, as a share of his height (acts.test.ts measures
   * it). */
  reach: number;
  /** One that loops goes on this long, in seconds, though its cause is over
   * sooner. */
  least: number;
}

const ONCE = { from: 0, look: null, least: 0 } as const;

export const ACTS: Readonly<Record<ActName, Act>> = Object.freeze({
  bow: Object.freeze({ ...ONCE, loop: false, head: true, fade: 0.25, reach: 0.235 }),
  // Held still, so its easing is his whole way there and back.
  listen: Object.freeze({ ...ONCE, loop: true, head: true, fade: 0.5, reach: 0.25 }),
  // He takes up his tome, or his quill, once, with his eyes on it.
  read: Object.freeze({ loop: true, from: 1, head: true, look: { yaw: 4, pitch: -38 }, fade: 0.45, reach: 0.274, least: 2 }),
  write: Object.freeze({ loop: true, from: 0.7, head: true, look: { yaw: -24, pitch: -8 }, fade: 0.45, reach: 0.375, least: 2 }),
});
export const ACT_NAMES = Object.keys(ACTS) as ActName[];

/** What he does for an act the brain names, if it names one: nothing for one
 * there is no clip for yet, or that only a newer brain knows. */
export function workOf(act: string | null | undefined): ActName | null {
  return (["read", "write"] as const).find((work) => work === act) ?? null;
}

/** Room left between his furthest reach and his window's side, for his
 * coat's swing and his own, as a share of his height. */
export const SPARE = 0.02;
/** Seconds from his first frame to his bow, for an eye to find him. */
export const FIRST_BOW_S = 0.6;

/** How things stand this frame. */
export interface Standing {
  /** Push-to-talk is held. */
  listening: boolean;
  /** What a tool has him do. */
  work: ActName | null;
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
  /** Seconds since it began. */
  private since = 0;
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
    this.since += dt;
    const may = (act: ActName) => now.motion > 0 && ACTS[act].reach + SPARE <= now.room;
    const bows = this.due !== null && (this.due -= dt) <= 0;
    if (bows) this.due = null;
    const held = now.listening ? "listen" : now.work;
    if (held !== null && may(held)) return this.begin(held);
    if (this.on !== null && (!may(this.on) || (ACTS[this.on].loop && this.since >= ACTS[this.on].least))) return (this.on = null);
    if (bows && this.on === null && !now.busy && may("bow")) return this.begin("bow");
    return undefined;
  }

  private begin(act: ActName): ActName | undefined {
    if (this.on === act) return undefined;
    this.since = 0;
    return (this.on = act);
  }
}
