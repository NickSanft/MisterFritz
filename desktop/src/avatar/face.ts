/**
 * His face for his mood (plan 14 PR 11): the brain tells the page a reply's
 * mood (the `mood` frame, from the tag the model began it with), and his
 * model's expression for it eases in while the reply shows.
 *
 * The owner's mapping, subtle: dry is his resting face (no expression);
 * pleased is `happy` at 0.4 (a VRoid 0.x export's Joy), alarmed `surprised`
 * at 0.5 (the owner's export has it as a custom expression, `Surprised`),
 * weary `sad` at 0.4 (its Sorrow). An expression eases in over IN_MS and
 * out over OUT_MS, whatever the motion setting (his mouth moves under it,
 * unless the model's own expression is made to hold the mouth still, which
 * a VRM 1.0 model may be; a binary one shows nothing at these weights); a
 * new mood eases the old one out as it eases in.
 *
 * Those weights are for a human face, where the whole of an expression is
 * too much. A face of glyphs is drawn to be shown whole: `shown` is for it.
 * There one mood gives way to another, and never are two of them more than
 * one between them: each lays his glyphs out anew, and two at once would
 * throw them off his face.
 *
 * Kept pure: `set` says which mood to show (or none), `tick` moves it on by
 * a frame's time, `faces` is what to set on the model this frame. The page
 * ticks it from the paced loop, so it waits while he is parked.
 */
import { smoothstep } from "../shared/motion";
import { MOOD_NAME_VALUES, type MoodName } from "../shared/protocol";

/** An expression for a mood: the first of `names` the model has, at `weight`. */
export interface FaceFor {
  readonly names: readonly string[];
  readonly weight: number;
}

/** An expression now: `weight` of it on a human face, or `shown`, of 1, on
 * one made of glyphs. */
export interface FaceNow extends FaceFor {
  readonly shown: number;
}

/** His face for each mood; null is his resting face. */
export const FACES: Readonly<Record<MoodName, FaceFor | null>> = Object.freeze({
  dry: null,
  pleased: Object.freeze({ names: Object.freeze(["happy"]), weight: 0.4 }),
  alarmed: Object.freeze({ names: Object.freeze(["surprised", "Surprised"]), weight: 0.5 }),
  weary: Object.freeze({ names: Object.freeze(["sad"]), weight: 0.4 }),
});

/** How long an expression takes to come in, and to go, in milliseconds. A
 * mood lights his glyphs, and no glow here comes or goes faster than this. */
export const IN_MS = 330;
export const OUT_MS = 1000;
/** Closer than this to either end is at it. */
const SETTLE = 1e-9;

export class Face {
  private want: MoodName | null = null;
  /** Each mood's way in, 0 (not shown) to 1 (wholly shown), eased when set. */
  private readonly p = new Map<MoodName, number>(MOOD_NAME_VALUES.map((m) => [m, 0]));
  /** How much of each is shown now, how much was when the mood last changed,
   * and the milliseconds since. */
  private shown: Readonly<Record<MoodName, number>> = { dry: 0, pleased: 0, alarmed: 0, weary: 0 };
  private from = this.shown;
  private since = 0;

  /** The mood to show, or none (his resting face). */
  set(mood: MoodName | null): void {
    const want = mood !== null && this.p.has(mood) ? mood : null;
    if (want === this.want) return;
    const rested = this.rests();
    this.want = want;
    if (rested && this.rests()) return;
    this.from = this.shown;
    this.since = 0;
  }

  get mood(): MoodName | null {
    return this.want;
  }

  /** His resting face is wanted: no mood, or dry. */
  private rests(): boolean {
    return this.want === null || FACES[this.want] === null;
  }

  /** Move on by `dtMs` milliseconds: the mood shown comes in, every other goes. */
  tick(dtMs: number): void {
    const dt = Number.isFinite(dtMs) && dtMs > 0 ? dtMs : 0;
    for (const [m, p] of this.p) {
      const q = m === this.want ? p + dt / IN_MS : p - dt / OUT_MS;
      // Settles exactly: frame times that sum to the duration may leave a
      // rounding's worth either side.
      this.p.set(m, q >= 1 - SETTLE ? 1 : q <= SETTLE ? 0 : q);
    }
    this.since += dt;
    const rests = this.rests();
    const k = smoothstep(this.since / (rests ? OUT_MS : IN_MS));
    const to = (m: MoodName) => (m === this.want && !rests ? 1 : 0);
    const now = (m: MoodName) => this.from[m] + (to(m) - this.from[m]) * k;
    this.shown = { dry: now("dry"), pleased: now("pleased"), alarmed: now("alarmed"), weary: now("weary") };
  }

  /** Whether a mood is on its way in or out. */
  get easing(): boolean {
    return this.since < (this.rests() ? OUT_MS : IN_MS) || [...this.p.values()].some((p) => p > 0 && p < 1);
  }

  /** Every mood's expression and its weight now (0 when it isn't shown), so
   * one that has gone is set back to nothing. His resting face sets none. */
  faces(): FaceNow[] {
    const out: FaceNow[] = [];
    for (const [m, p] of this.p) {
      const face = FACES[m];
      if (face) out.push({ names: face.names, weight: face.weight * smoothstep(p), shown: this.shown[m] });
    }
    return out;
  }
}
