/**
 * A canvas for the study's tests and the orrery's: it draws nothing, but refuses what a real
 * one would drop without a word (a number that isn't one, a circle smaller
 * than nothing, a colour that can't be read) and keeps how far what was drawn
 * went.
 */
import { vi } from "vitest";
import type { Pen } from "./pen";

type Matrix = [number, number, number, number, number, number];

export interface Seen {
  left: number;
  top: number;
  right: number;
  bottom: number;
  /** How many things were filled, stroked or laid on it. */
  marks: number;
  /** Each canvas laid on it, how large it was, and where to. */
  laid: { width: number; left: number; top: number; right: number; bottom: number }[];
}

const COLOUR = /^(#[0-9a-f]{3,8}|rgba?\([\d., ]+\)|transparent)$/i;

function check(name: string, args: unknown[]): void {
  for (const a of args) if (typeof a === "number" && !Number.isFinite(a)) throw new Error(`${name}(${args.map(String).join(", ")})`);
  const radius = name === "arc" ? args[2] : name === "ellipse" ? Math.min(args[2] as number, args[3] as number) : 0;
  if ((radius as number) < 0) throw new Error(`${name}: a radius of ${radius}`);
}

class Path {
  points: [number, number][] = [];
  add(name: string, a: number[]): void {
    if (name === "moveTo" || name === "lineTo") this.points.push([a[0]!, a[1]!]);
    else if (name === "quadraticCurveTo") this.points.push([a[0]!, a[1]!], [a[2]!, a[3]!]);
    else if (name === "bezierCurveTo") this.points.push([a[0]!, a[1]!], [a[2]!, a[3]!], [a[4]!, a[5]!]);
    else if (name === "arc") this.points.push([a[0]! - a[2]!, a[1]! - a[2]!], [a[0]! + a[2]!, a[1]! + a[2]!]);
    else if (name === "ellipse") {
      const r = Math.max(a[2]!, a[3]!);
      this.points.push([a[0]! - (a[4] ? r : a[2]!), a[1]! - (a[4] ? r : a[3]!)], [a[0]! + (a[4] ? r : a[2]!), a[1]! + (a[4] ? r : a[3]!)]);
    } else if (name === "rect") this.points.push([a[0]!, a[1]!], [a[0]! + a[2]!, a[1]! + a[3]!]);
  }
}
const LINES = ["moveTo", "lineTo", "quadraticCurveTo", "bezierCurveTo", "arc", "ellipse", "rect"];

export class TestPath extends Path {}
for (const name of [...LINES, "closePath", "addPath"]) {
  (TestPath.prototype as unknown as Record<string, unknown>)[name] = function (this: Path, ...args: unknown[]) {
    check(name, args);
    if (name === "addPath") this.points.push(...(args[0] as Path).points);
    else this.add(name, args as number[]);
  };
}

type Edges = Pick<Seen, "left" | "top" | "right" | "bottom">;

/** Its pen, and what it saw, in the canvas's own pixels; in `each`, how far
 * every thing went, in the order they were drawn. */
export function testPen(canvas: unknown = { width: 0, height: 0 }, each?: Edges[]): { pen: Pen; seen: Seen } {
  const seen: Seen = { left: Infinity, top: Infinity, right: -Infinity, bottom: -Infinity, marks: 0, laid: [] };
  let m: Matrix = [1, 0, 0, 1, 0, 0];
  const kept: { m: Matrix; own: Record<string, unknown> }[] = [];
  let own: Record<string, unknown> = {};
  let path = new Path();
  const times = (n: Matrix): void => {
    const [a, b, c, d, e, f] = m;
    m = [a * n[0] + c * n[1], b * n[0] + d * n[1], a * n[2] + c * n[3], b * n[2] + d * n[3], a * n[4] + c * n[5] + e, b * n[4] + d * n[5] + f];
  };
  const mark = (points: readonly (readonly [number, number])[], out = 0): void => {
    seen.marks += 1;
    const its: Edges = { left: Infinity, top: Infinity, right: -Infinity, bottom: -Infinity };
    each?.push(its);
    for (const [x, y] of points) {
      const [px, py] = [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]];
      const r = out * Math.hypot(m[0], m[1]);
      for (const e of each ? [seen, its] : [seen]) {
        e.left = Math.min(e.left, px - r);
        e.top = Math.min(e.top, py - r);
        e.right = Math.max(e.right, px + r);
        e.bottom = Math.max(e.bottom, py + r);
      }
    }
  };
  const box = (x: number, y: number, w: number, h: number): [number, number][] => [[x, y], [x + w, y], [x, y + h], [x + w, y + h]];
  const gradient = (): unknown => ({
    addColorStop(at: number, colour: string) {
      if (!(at >= 0 && at <= 1) || !COLOUR.test(colour)) throw new Error(`addColorStop(${at}, ${colour})`);
    },
  });
  const does: Record<string, (...a: never[]) => unknown> = {
    beginPath: () => void (path = new Path()),
    closePath: () => undefined,
    save: () => void kept.push({ m, own: { ...own } }),
    restore: () => {
      const last = kept.pop();
      if (!last) throw new Error("restore without a save");
      ({ m, own } = last);
    },
    setTransform: (...n: number[]) => void (m = n as Matrix),
    translate: (x: number, y: number) => times([1, 0, 0, 1, x, y]),
    scale: (x: number, y: number) => times([x, 0, 0, y, 0, 0]),
    rotate: (a: number) => times([Math.cos(a), Math.sin(a), -Math.sin(a), Math.cos(a), 0, 0]),
    fill: (p?: unknown) => mark((p instanceof Path ? p : path).points),
    stroke: (p?: unknown) => mark((p instanceof Path ? p : path).points, ((own.lineWidth as number | undefined) ?? 1) / 2),
    clip: () => undefined,
    fillRect: (x: number, y: number, w: number, h: number) => mark(box(x, y, w, h)),
    clearRect: () => undefined,
    setLineDash: () => undefined,
    drawImage: (image: { width: number; height: number }, ...a: number[]) => {
      if (!(image.width > 0 && image.height > 0)) throw new Error("drawImage of an empty canvas");
      const [x, y, w, h] = a.length > 4 ? a.slice(4) : a;
      mark(box(x!, y!, w ?? image.width, h ?? image.height));
      const [right, bottom] = [x! + (w ?? image.width), y! + (h ?? image.height)];
      seen.laid.push({ width: image.width, left: m[0] * x! + m[4], top: m[3] * y! + m[5], right: m[0] * right + m[4], bottom: m[3] * bottom + m[5] });
    },
    putImageData: () => void (seen.marks += 1),
    createLinearGradient: gradient,
    createRadialGradient: gradient,
    createConicGradient: gradient,
    fillText: (_: string, x: number, y: number) => mark([[x, y]]),
    createPattern: () => ({}),
  };
  const pen = new Proxy({} as Record<string, unknown>, {
    get: (_, k: string) => {
      if (k === "canvas") return canvas;
      if (LINES.includes(k)) return (...a: unknown[]) => {
        check(k, a);
        path.add(k, a as number[]);
      };
      const act = does[k];
      if (!act) return own[k];
      return (...a: unknown[]) => {
        check(k, a);
        return act(...(a as never[]));
      };
    },
    set: (_, k: string, v) => {
      if (k === "globalAlpha" && !(v >= 0 && v <= 1)) throw new Error(`globalAlpha of ${v}`);
      if (k === "lineWidth" && !(v > 0 && v < Infinity)) throw new Error(`lineWidth of ${v}`);
      if ((k === "fillStyle" || k === "strokeStyle") && typeof v === "string" && !COLOUR.test(v)) throw new Error(`${k} of ${v}`);
      if (k === "filter" && !/^(none|blur\([\d.]+px\))$/.test(v)) throw new Error(`filter of ${v}`);
      own[k] = v;
      return true;
    },
  }) as unknown as Pen;
  return { pen, seen };
}

/** The page's own things that a study needs, for a test run without them;
 * every canvas made for it. */
export function stubCanvases(): { width: number; height: number }[] {
  const made: { width: number; height: number }[] = [];
  vi.stubGlobal("Path2D", TestPath);
  vi.stubGlobal("ImageData", class {
    readonly data: Uint8ClampedArray;
    constructor(readonly width: number, readonly height: number) {
      this.data = new Uint8ClampedArray(width * height * 4);
    }
  });
  vi.stubGlobal("OffscreenCanvas", class {
    private pen: Pen | null = null;
    constructor(public width: number, public height: number) {
      if (!(width > 0 && height > 0 && Number.isInteger(width) && Number.isInteger(height))) throw new Error(`a canvas of ${width} by ${height}`);
      made.push(this);
    }
    getContext(): Pen {
      return (this.pen ??= testPen(this).pen);
    }
  });
  return made;
}
