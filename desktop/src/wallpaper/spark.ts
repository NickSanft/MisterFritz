/**
 * The spark on the study circle's threads: one at a time, out along each lit
 * thread in its turn, with a rest between two. It is a small streak on a
 * small canvas of its own (overlay.ts), so a step of it draws next to nothing
 * of the page, and the circle under it isn't drawn for it (plan 28, F1).
 *
 * It keeps the scene's time, not the clock's: slower at Ambient than Rich.
 */
import { NODES, type NodeName, type Point } from "./circle";

/** Seconds of scene time for a spark to run its thread, and until the next
 * one sets out. */
export const SPARK_S = 7;
export const SPARK_REST_S = 10;
/** How far it goes between two of its frames, and how long a tail it draws,
 * in CSS pixels: longer than the step, so it is seen to run and not to hop. */
export const SPARK_STEP = 6;
export const SPARK_TAIL = 12;
/** Its head's radius. */
const HEAD_R = 1.6;
/** How far from its head anything of it is drawn, in CSS pixels. */
export const SPARK_REACH = SPARK_TAIL + HEAD_R + 1;

export class Spark {
  private name: NodeName | null = null;
  /** The thread it last ran. */
  private last: NodeName | null = null;
  /** The scene time it set out at, or will. */
  private from = SPARK_REST_S;
  /** The scene time it was last asked for. */
  private asked = 0;

  /** The thread it is on at scene time `t`, and how far along (0 to 1);
   * null while there is none. `lit`: the threads it may run. A thread gone
   * dark under it ends it. */
  at(t: number, lit: readonly NodeName[]): { name: NodeName; along: number } | null {
    this.asked = t;
    if (this.name !== null && (t - this.from >= SPARK_S || !lit.includes(this.name))) {
      this.last = this.name;
      this.name = null;
      this.from = t + SPARK_REST_S;
    }
    if (this.name === null && t >= this.from) {
      this.name = turnAfter(this.last, lit);
      this.from = this.name === null ? t + SPARK_REST_S : t;
    }
    return this.name === null ? null : { name: this.name, along: Math.max(0, t - this.from) / SPARK_S };
  }

  /** The scene time it is next to be drawn at, on a thread `length` CSS
   * pixels long. */
  next(length: number): number {
    return this.name === null ? this.from : this.asked + (SPARK_STEP * SPARK_S) / Math.max(SPARK_STEP, length);
  }
}

/** The lit thread whose turn it is, after `last`, in the ring's order. */
function turnAfter(last: NodeName | null, lit: readonly NodeName[]): NodeName | null {
  const at = last === null ? -1 : NODES.indexOf(last);
  return NODES.slice(at + 1).concat(NODES.slice(0, at + 1)).find((n) => lit.includes(n)) ?? null;
}

/** Where a spark `along` a thread is. Pure. */
export function sparkAt({ from, to }: { from: Point; to: Point }, along: number): Point {
  return { x: from.x + (to.x - from.x) * along, y: from.y + (to.y - from.y) * along };
}

/** The part of a 2D context a spark uses, so tests can watch it. */
export type SparkPainter = Pick<
  CanvasRenderingContext2D,
  "save" | "restore" | "beginPath" | "moveTo" | "lineTo" | "arc" | "stroke" | "fill" | "globalAlpha" | "lineCap" | "lineWidth" | "strokeStyle" | "fillStyle"
>;

/** How much of the head's light, and of its width, each part of the tail
 * has, from the head back. */
const TAIL = [0.7, 0.45, 0.2] as const;

/** Draw it: faint, as far as `strength` goes, coming up and going out along
 * its way. */
export function drawSpark(ctx: SparkPainter, thread: { from: Point; to: Point }, along: number, presence: number, colour: string, strength = 0.3): void {
  const { from, to } = thread;
  const at = sparkAt(thread, along);
  const long = Math.hypot(to.x - from.x, to.y - from.y) || 1;
  // One pixel back towards the core.
  const back = { x: (from.x - to.x) / long, y: (from.y - to.y) / long };
  const alpha = strength * Math.sin(Math.PI * along) * presence;
  ctx.save();
  ctx.fillStyle = colour;
  ctx.strokeStyle = colour;
  ctx.lineCap = "butt";
  ctx.globalAlpha = alpha;
  ctx.beginPath();
  ctx.arc(at.x, at.y, HEAD_R, 0, Math.PI * 2);
  ctx.fill();
  const part = SPARK_TAIL / TAIL.length;
  TAIL.forEach((k, i) => {
    ctx.globalAlpha = alpha * k;
    ctx.lineWidth = 2 * HEAD_R * k;
    ctx.beginPath();
    ctx.moveTo(at.x + back.x * part * i, at.y + back.y * part * i);
    ctx.lineTo(at.x + back.x * part * (i + 1), at.y + back.y * part * (i + 1));
    ctx.stroke();
  });
  ctx.restore();
}
