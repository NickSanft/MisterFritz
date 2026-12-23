/**
 * His page's side of the tour (plans/20-demo-tour.md, T2): a step as the
 * shell hands it (`tour.rs`'s `Perform`), performed. Pure, on the page's
 * clock (main.ts carries it out):
 *
 * - **His acts**, one after another, each for as long as its clip runs on
 *   the model he wears; the last held until the step is over, so a looped
 *   one (his listening pose, his tome) goes on while he speaks. An act named
 *   for a mood is that mood in his face too. With no motion he does none of
 *   them (acts.ts), so they take no time, but for a mood's, in his face;
 *   as the motion was when the step began, to its end.
 * - **His words** in his bubble, the line's gaps filled (src/shared/tour.ts),
 *   an example under it shown as one and never said. They are spoken in his
 *   voice when the step says so and the voice is there; a step never waits
 *   for his voice.
 * - **The hop**: the card he visits, kept while the step is on, as a tool's
 *   would be; hop.ts goes there through the shell's own checks.
 * - **The study's cards** (T4): those on show, as the shell hands them, each
 *   rung TOUR.ringS seconds in turn; with none on show the step falls back
 *   (the panel says why, for as long as it takes to read, and longer where
 *   trying again may mend it). What it shows, and how long it lasts, is
 *   told the shell as it changes.
 * - **Falling back** for the hop: the shell refused his visit, or his model
 *   can't vanish, so he snaps where he stands, and the step falls back too,
 *   lasting at least as long from then as that takes. With no motion there is no hop, nor any snap: the step is as it
 *   is.
 * - **Done**: once its acts, its words, its cards and its own length have all
 *   had their time, and the pause after, and he is home from any hop, the
 *   turn is told once. Paused, its time stands still.
 *
 * A turn handed out anew (Back, or a step played again) begins it again.
 */
import { TOUR, asWhy, fallbackCaption, fallbackSeconds, fill, stepSeconds, type Daypart, type TourStep, type Why } from "../shared/tour";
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
 * its turn, whether it starts held, whether he says it aloud, the keys his
 * line names, its cards on show, to ring, and why none is, if none is. */
export interface StepMessage {
  step: number;
  turn: number;
  paused: boolean;
  spoken: boolean;
  keys: TourKeys;
  cards: string[];
  unseen: Why | null;
}

/** What a step shows now: the card rung, why it falls back, if it does, and
 * how long it lasts, in milliseconds. */
export interface Shows {
  card: string | null;
  fallback: Why | null;
  lastsMs: number;
}

/** What turn `turn` shows, for the shell (`avatar_tour_shows`). */
export interface ShowsMessage extends Shows {
  turn: number;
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
  // Only the step's own cards, each once.
  const its = TOUR.steps[o.step]!.cards ?? [];
  const cards: unknown = o.cards;
  if (!Array.isArray(cards) || !cards.every((c: unknown, i) => typeof c === "string" && its.includes(c) && cards.indexOf(c) === i)) return null;
  const unseen = asWhy(o.unseen);
  if (o.unseen !== null && unseen === null) return null;
  return { step: o.step, turn: o.turn, paused: o.paused, spoken: o.spoken, keys: { prompt: k.prompt, ptt: k.ptt }, cards: [...(cards as string[])], unseen };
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
  /** The theme's motion, 0 to 1 (1 if not said). */
  motion?: () => number;
  /** The time of day, now. */
  daypart: () => Daypart;
}

export class Tour {
  private on: {
    n: number;
    step: TourStep;
    acts: ActName[];
    seconds: number;
    said: string | null;
    cards: string[];
    fallback: Why | null;
    /** What the shell was last told it shows. */
    told: Shows;
  } | null = null;
  private t = 0;
  private paused = false;
  /** The step on began with no motion. */
  private still = false;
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

  /** What the step shows now: the card rung (none once they all have been),
   * why it falls back, if it does, and how long it lasts. */
  get shows(): Shows | null {
    const on = this.on;
    if (!on) return null;
    return { card: on.cards[Math.floor(this.t / TOUR.ringS)] ?? null, fallback: on.fallback, lastsMs: Math.round(on.seconds * 1000) };
  }

  /** What the step shows, for the shell, once each time it changes; null
   * otherwise. As a step begins it shows nothing, as the shell has it, and
   * lasts it doesn't know how long. */
  showsNow(): ShowsMessage | null {
    const on = this.on;
    const s = this.shows;
    if (!on || !s || (s.card === on.told.card && s.fallback === on.told.fallback && s.lastsMs === on.told.lastsMs)) return null;
    on.told = s;
    return { turn: on.n, ...s };
  }

  /** The step falls back from now on, for `why`, if there is anything to
   * say of it, and lasts long enough from now for that. */
  fallBack(why: Why): void {
    const on = this.on;
    if (!on || on.fallback !== null || fallbackCaption(on.step, why) === null) return;
    on.fallback = why;
    on.seconds = Math.max(on.seconds, this.t + fallbackSeconds(on.step, why) + TOUR.pauseS);
  }

  /** Held: the step's time stands still. */
  get holding(): boolean {
    return this.paused;
  }

  /** Begin the step the shell hands over: what to show, and what to say. */
  perform(m: StepMessage): Begun {
    const step = TOUR.steps[m.step]!;
    this.still = (this.deps.motion?.() ?? 1) <= 0;
    const said = step.line === null ? null : fill(step.line, { daypart: this.deps.daypart(), keys: m.keys });
    const acts = step.acts.filter(isAct);
    // Its cards, and none on show: it falls back.
    const fallback = (step.cards?.length ?? 0) > 0 && m.cards.length === 0 ? (m.unseen ?? "other") : null;
    const seconds = stepSeconds(step, said, (a) => (isAct(a) ? this.secondsOf(a) : 0), { cards: m.cards.length, fallback });
    this.on = { n: m.turn, step, acts, seconds, said, cards: m.cards, fallback, told: { card: null, fallback: null, lastsMs: 0 } };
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
    if (this.still && MOODS[act] === undefined) return 0;
    const s = this.deps.actSeconds(act);
    return Number.isFinite(s) && s > 0 ? s : 0;
  }
}
