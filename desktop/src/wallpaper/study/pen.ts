/**
 * What the study (plan 28, F3) is drawn with: colours as three numbers, mixed
 * and lit before they are written out, and a few strokes used all over it.
 */

export type Rgb = readonly [number, number, number];
export type Point = readonly [number, number];
export type Pen = CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;

export const TAU = Math.PI * 2;

export const clamp = (v: number, low = 0, high = 1): number => Math.max(low, Math.min(high, v));

/** From 0 at `a` to 1 at `b`, easing at both ends. */
export function smooth(a: number, b: number, v: number): number {
  const k = clamp((v - a) / (b - a));
  return k * k * (3 - 2 * k);
}

export const between = (a: number, b: number, k: number): number => a + (b - a) * k;

export const mix = (a: Rgb, b: Rgb, k: number): Rgb => [between(a[0], b[0], k), between(a[1], b[1], k), between(a[2], b[2], k)];

export const lit = (c: Rgb, k: number): Rgb => [c[0] * k, c[1] * k, c[2] * k];

const byte = (v: number): number => Math.round(clamp(v, 0, 255));

export const css = (c: Rgb, alpha = 1): string => `rgba(${byte(c[0])},${byte(c[1])},${byte(c[2])},${clamp(alpha)})`;

/** The same numbers at every start: a room whose books changed places would
 * not be a room (Park and Miller's minimal standard). */
export function numbers(seed: number): () => number {
  let s = seed;
  return () => (s = (s * 16807) % 2147483647) / 2147483647;
}

export function shape(pen: Pen, points: readonly Point[], fill: string | CanvasGradient): void {
  pen.beginPath();
  points.forEach(([x, y], i) => (i ? pen.lineTo(x, y) : pen.moveTo(x, y)));
  pen.closePath();
  pen.fillStyle = fill;
  pen.fill();
}

export function line(pen: Pen, a: Point, b: Point, style: string, width = 1): void {
  pen.beginPath();
  pen.moveTo(a[0], a[1]);
  pen.lineTo(b[0], b[1]);
  pen.strokeStyle = style;
  pen.lineWidth = width;
  pen.stroke();
}

export function disc(pen: Pen, x: number, y: number, r: number, fill: string): void {
  pen.beginPath();
  pen.arc(x, y, r, 0, TAU);
  pen.fillStyle = fill;
  pen.fill();
}
