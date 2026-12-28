/**
 * The light near Fritz goes by what he is doing (plan 28, F5): moonlight
 * while he listens, his accent's while he thinks, a candle's while he speaks.
 * It comes, changes and goes over most of a second and stays just as it is in
 * between, so that a long answer pulls nobody's eye, and draws nothing.
 *
 * It is on a small canvas of its own (overlay.ts), under what else is round
 * him, and only while the scene moves by itself: held still, there is none.
 */
import { feetOf } from "./study/shadow";
import { TAU, clamp, css, mix, smooth, type Pen, type Rgb } from "./study/pen";
import type { Doing } from "../shared/doing";
import type { Accent } from "../shared/settings";
import { steady, type Layer } from "./due";
import type { Follow } from "./follow";
import type { Overlay } from "./overlay";

/** How long it takes to change, and between two steps of that; and between
 * two frames of it while it goes with him, and while he only comes or goes
 * (ms). */
export const CHANGE_MS = 900;
const STEP_MS = 100;
const MOVING_MS = 1000 / 30;

export interface Tint {
  colour: Rgb;
  /** How much of it there is where there is most, 0 to 1. */
  strength: number;
}

const THINKING: Record<Accent, { dark: Rgb; light: Rgb }> = {
  brand: { dark: [142, 112, 255], light: [108, 76, 235] },
  abyssal: { dark: [74, 189, 224], light: [27, 106, 139] },
  ember: { dark: [242, 112, 82], light: [190, 74, 30] },
};

/** The light he does a thing in, on a page of that accent, light or dark. */
export function tintOf(doing: Doing, accent: Accent, light: boolean): Tint {
  const strength = light ? 0.2 : 0.3;
  switch (doing) {
    case "listening":
      return { colour: light ? [56, 118, 226] : [152, 178, 255], strength };
    case "thinking":
      return { colour: THINKING[accent][light ? "light" : "dark"], strength };
    case "speaking":
      return { colour: light ? [214, 132, 24] : [255, 188, 106], strength };
    default:
      return { colour: [0, 0, 0], strength: 0 };
  }
}

/** One on its way to another, `k` of it: a light that comes or goes keeps its
 * colour. Pure. */
export function changing(from: Tint, to: Tint, k: number): Tint {
  const strength = from.strength + (to.strength - from.strength) * k;
  if (from.strength <= 0) return { colour: to.colour, strength };
  if (to.strength <= 0) return { colour: from.colour, strength };
  return { colour: mix(from.colour, to.colour, k), strength };
}

/** Where the light is, and how it is drawn there. */
export interface Shape {
  x: number;
  y: number;
  reach: number;
  paint(pen: Pen, tint: Tint): void;
}

/** A round light, `flat` as high as it is wide. */
function round(pen: Pen, x: number, y: number, r: number, flat: number, { colour, strength }: Tint): void {
  pen.save();
  pen.translate(x, y);
  pen.scale(1, flat);
  const g = pen.createRadialGradient(0, 0, 0, 0, 0, r);
  // As a light's own, and not a disc's: most of it near the middle, and no
  // edge where it ends.
  for (const [at, k] of [[0, 1], [0.25, 0.72], [0.5, 0.33], [0.75, 0.09], [1, 0]] as const) g.addColorStop(at, css(colour, strength * k));
  pen.fillStyle = g;
  pen.beginPath();
  pen.arc(0, 0, r, 0, TAU);
  pen.fill();
  pen.restore();
}

/** At his core, within `r` of it. */
export const atCore = (him: { x: number; y: number }, r: number): Shape => ({
  x: him.x,
  y: him.y,
  reach: r,
  paint: (pen, tint) => round(pen, him.x, him.y, r, 1, tint),
});

/** A round thing on the study's floor, seen from its armchair. */
const FLAT = 0.24;
/** How much more of it there is on boards than in the air. */
const ON_BOARDS = 1.5;

/** In a room: in a pool on the floor round his feet, and none of it in the
 * air, which would be a fog before the window. Where he isn't on the floor at
 * all (`grounded`), softly behind him. */
export function inRoom(him: { x: number; y: number; size: number }, grounded: number): Shape {
  const feet = feetOf(him);
  const [halo, pool] = [feet.tall * 0.5, feet.tall * 0.72];
  if (grounded <= 0) return { x: him.x, y: him.y, reach: halo, paint: (pen, tint) => round(pen, him.x, him.y, halo, 1, { ...tint, strength: tint.strength * 0.5 }) };
  return {
    x: feet.x,
    y: feet.y,
    reach: pool,
    paint: (pen, tint) => round(pen, feet.x, feet.y, pool, FLAT, { ...tint, strength: tint.strength * ON_BOARDS * grounded }),
  };
}

/** The page round it (main.ts). */
export interface Page {
  overlay: Overlay<CanvasRenderingContext2D>;
  him: Follow;
  dpr(): number;
  /** The scene moves by itself now. */
  lively(): boolean;
  tint(doing: Doing): Tint;
  shape(): Shape;
}

export class Aura {
  readonly layer: Layer;
  private doing: Doing = "nothing";
  private from: Tint = { colour: [0, 0, 0], strength: 0 };
  /** Since when it has been changing, and when it was last drawn, by the
   * page's clock (ms). */
  private since = Number.NEGATIVE_INFINITY;
  private at = Number.NEGATIVE_INFINITY;
  /** Him, and it, as it was last drawn, and where he was then. */
  private drawn = "";
  private there = { x: Number.NaN, y: Number.NaN, size: Number.NaN };

  constructor(private readonly page: Page) {
    this.layer = {
      due: () => this.due(),
      box: () => {
        const { x, y, reach } = page.shape();
        return page.overlay.over(x, y, reach);
      },
      draw: () => this.draw(),
    };
  }

  /** What he is doing now: whether that is another thing. */
  set(doing: Doing): boolean {
    if (doing === this.doing) return false;
    const now = performance.now();
    this.from = this.tint(now);
    this.doing = doing;
    this.since = now;
    return true;
  }

  /** How much of a light there is, whichever: 0 to 1. */
  level(now: number): number {
    return clamp(this.tint(now).strength / this.page.tint("speaking").strength);
  }

  private tint(now: number): Tint {
    return changing(this.from, this.page.tint(this.doing), smooth(0, CHANGE_MS, now - this.since));
  }

  /** The light as it is to be at `now`, and what of him it goes by; none
   * where there is none to see. */
  private seen(now: number): { tint: Tint; as: string } | null {
    const { him, lively } = this.page;
    if (!lively()) return null;
    const tint = this.tint(now);
    const strength = tint.strength * him.presence;
    if (strength < 0.004) return null;
    return { tint: { ...tint, strength }, as: `${him.x} ${him.y} ${him.size} ${strength.toFixed(3)} ${tint.colour.map(Math.round).join()}` };
  }

  /** How soon after the last step the next is: he is moved in steps of his
   * own (follow.ts), which it is to keep up with. */
  private step(): number {
    const { him } = this.page;
    const { x, y, size } = this.there;
    return him.travelling || him.x !== x || him.y !== y || him.size !== size ? MOVING_MS : STEP_MS;
  }

  private due(): number {
    const now = performance.now();
    const seen = this.seen(now);
    if (!seen) {
      if (this.page.overlay.side > 0) return Number.NEGATIVE_INFINITY;
      // On its way, though there is nothing to see of it yet.
      const coming = this.page.lively() && this.page.him.presence > 0 && this.page.tint(this.doing).strength > 0;
      return coming && now - this.since < CHANGE_MS ? this.at + STEP_MS : Number.POSITIVE_INFINITY;
    }
    if (seen.as === this.drawn) return now - this.since < CHANGE_MS || this.page.him.moving ? this.at + STEP_MS : Number.POSITIVE_INFINITY;
    return this.at + this.step();
  }

  private draw(): void {
    const { overlay, him, shape, dpr } = this.page;
    const now = performance.now();
    this.at = steady(this.at, this.step(), now);
    this.there = { x: him.x, y: him.y, size: him.size };
    const seen = this.seen(now);
    this.drawn = seen?.as ?? "";
    if (!seen) {
      overlay.clear();
      return;
    }
    const { x, y, reach, paint } = shape();
    overlay.draw(x, y, reach, dpr(), (pen) => paint(pen, seen.tint));
  }
}
