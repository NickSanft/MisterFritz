/**
 * What the study and the orrery (plan 28, F3) are drawn with: colours as three
 * numbers, mixed and lit before they are written out, and a few strokes used
 * all over them.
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

/** The moon's face, `r` across half of it, with its middle at (`x`, `y`):
 * `lit` of it lit, its lit side turned `turn` from the right, over the `dark`
 * rest of it; with the seas it always has. */
export function moonFace(pen: Pen, x: number, y: number, r: number, lit: number, turn: number, dark: string): void {
  pen.save();
  pen.translate(x, y);
  disc(pen, 0, 0, r, dark);
  pen.save();
  pen.rotate(turn);
  pen.beginPath();
  pen.arc(0, 0, r, -Math.PI / 2, Math.PI / 2);
  pen.ellipse(0, 0, Math.abs(1 - 2 * lit) * r, r, 0, Math.PI / 2, -Math.PI / 2, lit < 0.5);
  pen.fillStyle = "#f1ebfb";
  pen.fill();
  pen.restore();
  pen.beginPath();
  pen.arc(0, 0, r, 0, TAU);
  pen.clip();
  for (const [dx, dy, a, b, alpha] of [[-0.32, -0.3, 0.34, 0.26, 0.2], [0.14, -0.2, 0.26, 0.2, 0.16], [-0.42, 0.2, 0.24, 0.34, 0.16], [0.2, 0.36, 0.2, 0.14, 0.14]] as const) {
    pen.beginPath();
    pen.ellipse(dx * r, dy * r, a * r, b * r, 0.5, 0, TAU);
    pen.fillStyle = css([96, 80, 150], alpha);
    pen.fill();
  }
  pen.restore();
}

/** A fine grain over a whole canvas of `width` by `height` of its own pixels,
 * which keeps the dark from banding. */
export function dither(pen: Pen, width: number, height: number): void {
  pen.setTransform(1, 0, 0, 1, 0, 0);
  pen.fillStyle = pen.createPattern(grain(), "repeat")!;
  pen.fillRect(0, 0, Math.ceil(width), Math.ceil(height));
}

let tile: OffscreenCanvas | null = null;
function grain(): OffscreenCanvas {
  if (tile) return tile;
  const side = 256;
  tile = new OffscreenCanvas(side, side);
  const dots = new ImageData(side, side);
  const next = numbers(5);
  for (let i = 0; i < dots.data.length; i += 4) {
    dots.data.fill(next() < 0.5 ? 0 : 255, i, i + 3);
    dots.data[i + 3] = 2 + next() * 6;
  }
  tile.getContext("2d")!.putImageData(dots, 0, 0);
  return tile;
}
