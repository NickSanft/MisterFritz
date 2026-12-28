/**
 * The six marks of his face, as the study wears them: in the rose window, on
 * the clock's dial and the paper, and on the backs of a few books. On a 24 by
 * 24 grid, as strokes.
 */
import type { Pen } from "./pen";

const MARKS = [
  ["M12 22V2M5 10 12 2 19 10", "M6 18H18"],
  ["M4.5 7.3A8 8 0 1 0 19.5 7.3"],
  ["M4 22V11A8 8 0 0 1 20 11V22", "M12 22V14"],
  ["M12 22V13M5 3C5 9 8 13 12 13S19 9 19 3"],
  ["M12 22V12M12 17H17", "M12 12A5 5 0 1 0 12 2 5 5 0 1 0 12 12"],
  ["M3 9C7 3 9 15 12 9S17 15 21 9", "M3 17C7 11 9 23 12 17S17 23 21 17"],
] as const;

let paths: Path2D[][] | null = null;

/** The `n`th of them (they go round), `size` across with its middle at
 * (`x`, `y`), turned by `turn`; `width` is its stroke's on the grid. */
export function mark(pen: Pen, n: number, x: number, y: number, size: number, turn: number, style: string, width = 1.7): void {
  paths ??= MARKS.map((m) => m.map((d) => new Path2D(d)));
  pen.save();
  pen.translate(x, y);
  pen.rotate(turn);
  pen.scale(size / 24, size / 24);
  pen.translate(-12, -12);
  pen.strokeStyle = style;
  pen.lineWidth = width;
  pen.lineCap = "round";
  pen.lineJoin = "round";
  for (const p of paths[n % MARKS.length]!) pen.stroke(p);
  pen.restore();
}
