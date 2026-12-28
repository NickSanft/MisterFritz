/**
 * Fritz's shadow on the study's floor (plan 28, F3): dark where he stands,
 * reaching towards the room from the window behind him, and away from the
 * candles. He is drawn over everything in a window of his own, at any size and
 * anywhere, so it is his size and at his feet, and there is none where there
 * is no floor.
 */
import { HEADROOM, MARGIN } from "../../avatar/framing";
import { FLOOR_Y, type Sheet } from "./camera";
import type { Hour } from "./hour";
import { TAU, clamp, css, shape, smooth, type Pen, type Rgb } from "./pen";

/** Where his soles are below his core (follow.ts), and how tall he stands,
 * as shares of his window's height (avatar/framing.ts, core_of in the
 * shell's wallpaper.rs). */
const TALL = (1 - HEADROOM) / (1 + 2 * MARGIN);
const BELOW = (1 - HEADROOM) / 2 - MARGIN * TALL;

export interface Feet {
  /** Between his soles, on the page, in CSS pixels. */
  x: number;
  y: number;
  /** How tall he stands. */
  tall: number;
}
export const feetOf = (him: { x: number; y: number; size: number }): Feet => ({ x: him.x, y: him.y + him.size * BELOW, tall: him.size * TALL });

/** How much of a shadow he has there: none on the wall, and all of it a step
 * into the room. */
export const grounded = (s: Sheet, feet: Feet): number => smooth(FLOOR_Y, FLOOR_Y + 34, feet.y / s.unit);

/** How far from his feet anything of it goes. */
export const reachOf = (feet: Feet): number => feet.tall * 0.56;

const DARK: Rgb = [8, 6, 14];

/** Draw it round his feet, `presence` of it, in the page's CSS pixels. */
export function drawShadow(pen: Pen, feet: Feet, h: Hour, presence: number, dpr: number): void {
  const { x, y, tall } = feet;
  // What these were drawn for: him 764 tall.
  const u = tall / 764;
  const from = 0.3 + 0.42 * clamp(h.strength);
  const soft = (r: number): string => `blur(${r * u * dpr}px)`;
  const blob = (dx: number, dy: number, rx: number, ry: number, alpha: number): void => {
    pen.beginPath();
    pen.ellipse(x + dx * u, y + dy * u, rx * u, ry * u, 0, 0, TAU);
    pen.fillStyle = css(DARK, alpha);
    pen.fill();
  };
  const cast = (points: readonly (readonly [number, number])[], alpha: number, dx: number, dy: number): void => {
    const g = pen.createLinearGradient(x, y, x + dx * u, y + dy * u);
    g.addColorStop(0, css(DARK, alpha));
    g.addColorStop(1, css(DARK, 0));
    shape(pen, points.map(([px, py]) => [x + px * u, y + py * u] as const), g);
  };
  pen.save();
  pen.globalAlpha = presence;
  // From the window: his legs, and the skirts of his coat between them.
  pen.filter = soft(6);
  for (const s of [-1, 1]) cast([[s * 32 - 17, -4], [s * 32 + 17, -4], [s * 48 + 34, 190], [s * 48 - 34, 190]], from, 0, 190);
  cast([[-58, 54], [58, 54], [94, 220], [-94, 220]], from * 0.7, 0, 220);
  // From the candles, at the left.
  if (h.candles > 0.1) cast([[-40, -8], [44, 4], [330, 60], [300, 20]], 0.34 * h.candles, 320, 44);
  pen.filter = soft(10);
  blob(0, -2, 96, 20, 0.5);
  pen.filter = soft(3);
  for (const s of [-1, 1]) blob(s * 32, 4, 26, 11, 0.85);
  pen.restore();
}
