/**
 * What he does, and when (plans/18-fritz-model.md, M4 to M6): the director of his
 * clips. Every frame the page says how things stand, and `tick` says which
 * act to begin, or that the one that is on is over.
 *
 * - One act at a time. Listening comes before his work, his work before a
 *   mood, and a mood before a bow.
 * - He bows as he first appears, and as his prompt opens; never while he has
 *   a turn to see to, nor over anything but a habit of his. A bow that can't be
 *   made when it is due isn't made later.
 * - He listens, leaning in with a hand to where an ear would be, for as long
 *   as push-to-talk is held.
 * - While a tool runs he does what the brain says it is (`Progress.act`): he
 *   reads a tome, writes in the air, or conjures. He leaves off when his words
 *   come, or the turn is over, but not before he has had time to be seen at
 *   it, unless to listen or for other work.
 * - His watch he looks at once a turn, and sees it back in his pocket though
 *   the tool is done sooner; and once for a reminder, which is a turn of the
 *   page's own (state.ts). A snap of his fingers, which sends his second hands
 *   off and has them back, is once a turn too; and so, at a card he has gone
 *   to, is laying what he has put on it there, his hand toward the card's side
 *   of the screen (hop.ts).
 * - His mood for an answer he shows with his body too, as soon as he has no
 *   work in hand, once a turn each: pleased he bows a little, a hand on his
 *   breast; alarmed he starts back; weary his shoulders drop. Cut short by
 *   work he shows it after that; by another turn, not again.
 * - Left alone he has his habits: every so often he sees to a cuff or his
 *   cravat, has his glyphs change places, or looks at his watch; never the
 *   same twice running, unless there is room for no other. At rich motion
 *   only, and he leaves off as soon as he is wanted.
 * - With no motion he does none of it, and stops what he is doing.
 * - An act that reaches further to a side than his window does isn't played:
 *   Arrange can make it narrow.
 *
 * Kept pure: main.ts plays what it says.
 */
import { MOTION_LEVELS } from "../divora/theme";
import type { MoodName } from "../shared/protocol";
import type { Play } from "./clips";

/** The shell's word that the owner has opened his prompt. */
export const GREET_EVENT = "avatar:greet";

export type ActName =
  | "bow" | "listen" | "read" | "write" | "watch" | "conjure" | "snap" | "lay_left" | "lay_right"
  | "pleased" | "alarmed" | "weary"
  | "cuff" | "cravat" | "glyphs";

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
  listen: Object.freeze({ ...ONCE, loop: true, head: true, fade: 0.5, reach: 0.254 }),
  // He takes up his tome, or his quill, once, with his eyes on it.
  read: Object.freeze({ loop: true, from: 1, head: true, look: { yaw: 4, pitch: -38 }, fade: 0.45, reach: 0.274, least: 2 }),
  write: Object.freeze({ loop: true, from: 0.7, head: true, look: { yaw: -24, pitch: -8 }, fade: 0.45, reach: 0.375, least: 2 }),
  // Out of his vest's pocket, open, a look, shut, and back in it.
  watch: Object.freeze({ ...ONCE, loop: false, head: true, look: { yaw: -6, pitch: -34 }, fade: 0.35, reach: 0.228 }),
  // His hands up, and then round and round: a sigil traced, and closed.
  conjure: Object.freeze({ loop: true, from: 0.75, head: true, look: { yaw: 0, pitch: -22 }, fade: 0.45, reach: 0.2875, least: 2 }),
  // A snap of his fingers, and his second hands are off and back.
  snap: Object.freeze({ ...ONCE, loop: false, head: true, fade: 0.35, reach: 0.34 }),
  // At a card: what he has put on it held up, laid there and pressed down,
  // with his eyes on it; toward the card's side of the screen, each the
  // other's mirror.
  lay_left: Object.freeze({ ...ONCE, loop: false, head: true, look: { yaw: -25, pitch: -12 }, fade: 0.35, reach: 0.335 }),
  lay_right: Object.freeze({ ...ONCE, loop: false, head: true, look: { yaw: 25, pitch: -12 }, fade: 0.35, reach: 0.335 }),
  // His moods, in his body.
  pleased: Object.freeze({ ...ONCE, loop: false, head: true, fade: 0.25, reach: 0.19 }),
  alarmed: Object.freeze({ ...ONCE, loop: false, head: false, fade: 0.2, reach: 0.297 }),
  weary: Object.freeze({ ...ONCE, loop: false, head: true, fade: 0.25, reach: 0.145 }),
  // What he does when he has nothing to do.
  cuff: Object.freeze({ ...ONCE, loop: false, head: true, look: { yaw: 6, pitch: -32 }, fade: 0.25, reach: 0.198 }),
  cravat: Object.freeze({ ...ONCE, loop: false, head: true, fade: 0.25, reach: 0.17 }),
  glyphs: Object.freeze({ ...ONCE, loop: false, head: true, fade: 0.35, reach: 0.14 }),
});
export const ACT_NAMES = Object.keys(ACTS) as ActName[];

/** What he does for an act the brain names, if it names one: nothing for one
 * there is no clip for yet, or that only a newer brain knows. */
export function workOf(act: string | null | undefined): ActName | null {
  return (["read", "write", "watch", "conjure", "snap"] as const).find((work) => work === act) ?? null;
}

/** What he does for a mood: nothing, when he is as dry as he always is. */
const GESTURES: Readonly<Record<MoodName, ActName | null>> = Object.freeze({ dry: null, pleased: "pleased", alarmed: "alarmed", weary: "weary" });
const isGesture = (act: ActName | null): boolean => act !== null && Object.values(GESTURES).includes(act);

/** His habits, and how many seconds he is left alone before the next: at the
 * least, and at the most. */
export const HABITS: readonly ActName[] = Object.freeze(["cuff", "cravat", "glyphs", "watch"] as const);
export const HABIT_S = Object.freeze({ least: 40, most: 120 });
/** Seconds into a look at his watch that he begins to shut it: one he took by
 * habit does until then for one he is to take. */
export const WATCHED_S = 3.4;

/** Room left between his furthest reach and his window's side, for his
 * coat's swing and his own, as a share of his height. */
export const SPARE = 0.02;
/** Seconds from his first frame to his bow, for an eye to find him. */
export const FIRST_BOW_S = 0.6;

/** How things stand this frame. */
export interface Standing {
  /** Push-to-talk is held. */
  listening: boolean;
  /** What a tool, or a reminder, has him do, and the turn it is for. */
  work: ActName | null;
  turn: string | null;
  /** The mood his face shows for that turn. */
  mood: MoodName | null;
  /** He has a turn to see to, or something left to say. */
  busy: boolean;
  /** Nobody wants anything of him: he isn't busy, no bubble of his stands,
   * and he isn't being moved about. */
  alone: boolean;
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
  /** The turn he last did each act for that is done once a turn. */
  private readonly did = new Map<ActName, string | null>();
  /** Seconds until a bow that is due. */
  private due: number | null = null;
  /** What is on is a habit of his. */
  private idling = false;
  /** Seconds left alone until the next, while he is; and the last one. */
  private rest: number | null = null;
  private last: ActName | null = null;

  constructor(private readonly random: () => number = Math.random) {}

  /** The act he is at, as far as the director knows. */
  get current(): ActName | null {
    return this.on;
  }

  /** He is to bow, `after` seconds from now. */
  greet(after = 0): void {
    this.due = after;
  }

  /** The act to begin now, null to leave off, or undefined: go on as he is. */
  tick(dt: number, now: Standing): ActName | null | undefined {
    // A bow, a look at his watch or a snap of his fingers ends by itself.
    if (!now.playing) this.on = null;
    this.since += dt;
    const may = (act: ActName) => now.motion > 0 && ACTS[act].reach + SPARE <= now.room;
    const bows = this.due !== null && (this.due -= dt) <= 0;
    if (bows) this.due = null;
    const still = (act: ActName | null) => (act !== null && (ACTS[act].loop || now.turn !== this.did.get(act)) && may(act) ? act : null);
    const work = still(now.work);
    if (now.listening && may("listen")) return this.begin("listen");
    if (work !== null) {
      if (isGesture(this.on)) this.did.delete(this.on!);
      if (this.idling && this.since >= WATCHED_S) this.on = null;
      return this.begin(work, now.turn);
    }
    const alone = now.alone && now.motion >= MOTION_LEVELS.rich;
    const over = this.on !== null && (!may(this.on) || (ACTS[this.on].loop && this.since >= ACTS[this.on].least)
      || (this.idling && !alone) || (isGesture(this.on) && now.turn !== this.did.get(this.on)));
    const free = this.on === null || this.idling;
    const mood = still(now.mood && GESTURES[now.mood]);
    if (mood !== null && (free || over)) return this.begin(mood, now.turn);
    if (bows && free && !now.busy && may("bow")) return this.begin("bow");
    if (over) return (this.on = null);
    return this.habit(dt, alone, may);
  }

  /** The next of his habits, once he has been left alone for long enough. */
  private habit(dt: number, alone: boolean, may: (act: ActName) => boolean): ActName | undefined {
    if (!alone || this.on !== null) {
      this.rest = null;
      return undefined;
    }
    this.rest ??= HABIT_S.least + (HABIT_S.most - HABIT_S.least) * this.random();
    if ((this.rest -= dt) > 0) return undefined;
    this.rest = null;
    const fit = HABITS.filter(may);
    const some = fit.length > 1 ? fit.filter((act) => act !== this.last) : fit;
    if (some.length === 0) return undefined;
    const next = (this.last = some[Math.floor(this.random() * some.length)]!);
    this.begin(next);
    this.idling = true;
    return next;
  }

  /** Begin it, unless he is at it already; `turn`, if it is for one. */
  private begin(act: ActName, turn?: string | null): ActName | undefined {
    if (turn !== undefined) this.did.set(act, turn);
    this.idling = false;
    if (this.on === act) return undefined;
    this.since = 0;
    return (this.on = act);
  }
}
