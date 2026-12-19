/**
 * His page's side of the tour (plans/20-demo-tour.md, T2): a step as the
 * shell hands it (`tour.rs`'s `Perform`), performed. Pure, on the page's
 * clock (main.ts carries it out):
 *
 * - **His acts**, one after another, each for as long as its clip runs on
 *   the model he wears; the last held until the step is over, so a looped
 *   one (his listening pose, his tome) goes on while he speaks. An act named
 *   for a mood is that mood in his face too.
 * - **His words** in his bubble, the line's gaps filled (src/shared/tour.ts),
 *   an example under it shown as one and never said. They are spoken in his
 *   voice when the step says so and the voice is there; a step never waits
 *   for his voice.
 * - **The hop**: the card he visits, kept while the step is on, as a tool's
 *   would be; hop.ts goes there through the shell's own checks.
 * - **Done**: once its acts, its words, its cards and its own length have all
 *   had their time, and the pause after, and he is home from any hop, the
 *   turn is told once. Paused, its time stands still.
 *
 * A turn handed out anew (Back, or a step played again) begins it again.
 */
import { TOUR, fill, stepSeconds, type Daypart, type TourStep } from "../shared/tour";
import type { MoodName } from "../shared/protocol";
import { ACT_NAMES, type ActName } from "./acts";

/** His turn for tour turn `n`, as the director and his bubble see it. */
export const TOUR_PREFIX = "tour-";
export const tourTurn = (n: number): string => `${TOUR_PREFIX}${n}`;

/** The person's own keys, as Settings has them: null for one not bound. */
export interface TourKeys {
  prompt: string | null;
  ptt: string | null;
}

/** A step as the shell hands it (`tour_host.rs`'s `StepPayload`): the step,
 * its turn, whether it starts held, whether he says it aloud, and the keys
 * his line names. */
export interface StepMessage {
  step: number;
  turn: number;
  paused: boolean;
  spoken: boolean;
  keys: TourKeys;
}

const count = (v: unknown): v is number => typeof v === "number" && Number.isSafeInteger(v) && v >= 0;
const key = (v: unknown): v is string | null => v === null || typeof v === "string";

/** A step from the wire: null for anything else, or a step the script hasn't. */
export function parseStep(v: unknown): StepMessage | null {
  if (typeof v !== "object" || v === null) return null;
  const o = v as Record<string, unknown>;
  if (!count(o.step) || o.step >= TOUR.steps.length || !count(o.turn) || o.turn === 0) return null;
  if (typeof o.paused !== "boolean" || typeof o.spoken !== "boolean") return null;
  const k = o.keys as Record<string, unknown> | null | undefined;
  if (typeof k !== "object" || k === null || !key(k.prompt) || !key(k.ptt)) return null;
  return { step: o.step, turn: o.turn, paused: o.paused, spoken: o.spoken, keys: { prompt: k.prompt, ptt: k.ptt } };
}

/** The acts named for a mood, and the mood each is. */
const MOODS: Readonly<Partial<Record<ActName, MoodName>>> = Object.freeze({ pleased: "pleased", alarmed: "alarmed", weary: "weary" });

const isAct = (a: string): a is ActName => (ACT_NAMES as readonly string[]).includes(a);

/** What a step begins with: his turn, his bubble's text (none without a
 * line), and what he says aloud (none unless it is spoken). */
export interface Begun {
  turnId: string;
  bubble: string | null;
  say: string | null;
}

export interface TourDeps {
  /** How long an act runs on the model he wears, in seconds. */
  actSeconds: (act: ActName) => number;
  /** The time of day, now. */
  daypart: () => Daypart;
}

export class Tour {
  private on: { n: number; step: TourStep; acts: ActName[]; seconds: number; said: string | null } | null = null;
  private t = 0;
  private paused = false;
  private told = false;

  constructor(private readonly deps: TourDeps) {}

  /** A step is on, done or not. */
  get active(): boolean {
    return this.on !== null;
  }

  /** The turn on, for the director and the hop. */
  get turn(): string | null {
    return this.on && tourTurn(this.on.n);
  }

  /** The act he is to be at now. */
  get act(): ActName | null {
    const on = this.on;
    if (!on || on.acts.length === 0) return null;
    let end = 0;
    for (const act of on.acts) {
      end += this.secondsOf(act);
      if (this.t < end) return act;
    }
    return on.acts[on.acts.length - 1]!;
  }

  /** His mood now: the act's, if it is named for one. */
  get mood(): MoodName | null {
    const act = this.act;
    return act === null ? null : (MOODS[act] ?? null);
  }

  /** The card he visits while the step is on. */
  get place(): string | null {
    return this.on?.step.hop ?? null;
  }

  /** Held: the step's time stands still. */
  get holding(): boolean {
    return this.paused;
  }

  /** Begin the step the shell hands over: what to show, and what to say. */
  perform(m: StepMessage): Begun {
    const step = TOUR.steps[m.step]!;
    const said = step.line === null ? null : fill(step.line, { daypart: this.deps.daypart(), keys: m.keys });
    const acts = step.acts.filter(isAct);
    this.on = { n: m.turn, step, acts, seconds: stepSeconds(step, said, (a) => (isAct(a) ? this.secondsOf(a) : 0)), said };
    this.t = 0;
    this.paused = m.paused;
    this.told = false;
    const bubble = said === null ? null : step.example ? `${said}\n${step.example}` : said;
    return { turnId: tourTurn(m.turn), bubble, say: m.spoken ? said : null };
  }

  pause(): void {
    if (this.on) this.paused = true;
  }

  resume(): void {
    this.paused = false;
  }

  /** The tour left off: nothing more is done or told. */
  halt(): void {
    this.on = null;
    this.paused = false;
  }

  /** Move on `dt` seconds; `away`: he is still out on a hop. The turn whose
   * step is done, once, or null. */
  tick(dt: number, away: boolean): number | null {
    const on = this.on;
    if (!on || this.paused) return null;
    if (Number.isFinite(dt) && dt > 0) this.t += dt;
    if (this.told || this.t < on.seconds || away) return null;
    this.told = true;
    return on.n;
  }

  private secondsOf(act: ActName): number {
    const s = this.deps.actSeconds(act);
    return Number.isFinite(s) && s > 0 ? s : 0;
  }
}
