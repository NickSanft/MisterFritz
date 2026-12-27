/**
 * The study scene's backdrop (plan 14, PR 12): the owner's mood's
 * `--bg`/`--surface` ramp as one soft radial light that drifts very slowly
 * over the monitor, by the clock: it stands where the hour has it, so a
 * frame drawn at any time is a true one. It fills the screen, which is what
 * costs, so it is drawn as the minute turns (LIGHT_S) and no oftener, and
 * every ten where the scene rests (main.ts).
 */

/** The colours the backdrop is drawn in, from the page's own tokens. */
export interface Ramp {
  /** The page's colour: the light's edge, and everything beyond it. */
  bg: string;
  /** Halfway out. */
  mid: string;
  /** The light's centre. */
  core: string;
}

/** The ramp from the tokens as the page wears them now: a light theme's
 * lightest surface at the centre, a dark one's third. Null while a token
 * is missing (the stylesheet hasn't applied). */
export function rampOf(style: Pick<CSSStyleDeclaration, "getPropertyValue">, light: boolean): Ramp | null {
  const read = (name: string): string => style.getPropertyValue(name).trim();
  const bg = read("--bg");
  const mid = read("--surface-1");
  const core = read(light ? "--surface-0" : "--surface-2");
  return bg && mid && core ? { bg, mid, core } : null;
}

/** Seconds between two lights. */
export const LIGHT_S = 60;

/** How long the light takes to wander across and back, in seconds, sideways
 * and up and down: slow enough that no one sees it move, only that it has.
 * In a minute no pixel changes by more than one shade of its 255, in any
 * mood, dark or light. Unequal, so its path never repeats exactly. */
export const DRIFT_S = { x: 3120, y: 4440 } as const;

/** Where the light rests, and how far it wanders, as fractions of the
 * page: a little above the middle. */
const REST = { x: 0.5, y: 0.42 } as const;
const WANDER = { x: 0.16, y: 0.1 } as const;

export interface Glow {
  /** The centre, as fractions of the page's width and height. */
  x: number;
  y: number;
}

/** Where the light is at `t` seconds by the clock (since 1970). Pure. */
export function glowAt(t: number): Glow {
  const s = Number.isFinite(t) ? t : 0;
  return {
    x: REST.x + WANDER.x * Math.sin((2 * Math.PI * s) / DRIFT_S.x),
    y: REST.y + WANDER.y * Math.sin((2 * Math.PI * s) / DRIFT_S.y),
  };
}

/** Milliseconds from `ms` (`Date.now()`) until the next light is due, as the
 * minute turns; the one after, when that is no more than `early` away and
 * this one was drawn for it. Pure. */
export function untilLight(ms: number, early: number): number {
  const each = LIGHT_S * 1000;
  const left = each - (((ms % each) + each) % each);
  return left <= early ? left + each : left;
}

/** The light's reach: past the far corners from anywhere it wanders. */
export function reach(width: number, height: number): number {
  return Math.hypot(width, height) * 0.85;
}

/** The part of a 2D context the backdrop uses, so tests can watch it. */
export interface Painter {
  fillStyle: string | CanvasGradient | CanvasPattern;
  fillRect(x: number, y: number, w: number, h: number): void;
  createRadialGradient(x0: number, y0: number, r0: number, x1: number, y1: number, r1: number): CanvasGradient;
}

/** Paint the backdrop over all of a `width` × `height` page (CSS pixels):
 * the page's colour, then the light at `glow`. */
export function paint(ctx: Painter, width: number, height: number, ramp: Ramp, glow: Glow): void {
  ctx.fillStyle = ramp.bg;
  ctx.fillRect(0, 0, width, height);
  const cx = glow.x * width;
  const cy = glow.y * height;
  const g = ctx.createRadialGradient(cx, cy, 0, cx, cy, reach(width, height));
  g.addColorStop(0, ramp.core);
  g.addColorStop(0.42, ramp.mid);
  g.addColorStop(1, ramp.bg);
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, width, height);
}
